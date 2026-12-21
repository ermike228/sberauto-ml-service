from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import SGDClassifier
from sklearn.metrics import average_precision_score, classification_report, f1_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.features import (
    CATEGORICAL_FEATURES,
    MODEL_FEATURES,
    NUMERIC_FEATURES,
    add_features,
    build_target_from_hits_csv,
    build_target_from_hits_pickle,
)


def make_ohe(min_frequency: int | None = 50) -> OneHotEncoder:
    try:
        return OneHotEncoder(handle_unknown='ignore', min_frequency=min_frequency, sparse_output=True)
    except TypeError:
        return OneHotEncoder(handle_unknown='ignore', sparse=True)


def read_sessions(path: str) -> pd.DataFrame:
    suffix = Path(path).suffix.lower()
    if suffix == '.pkl':
        df = pd.read_pickle(path)
    elif suffix == '.csv':
        df = pd.read_csv(path, dtype={'session_id': 'string', 'client_id': 'string'}, low_memory=False)
    else:
        raise ValueError(f'Unsupported sessions file format: {suffix}. Use .csv or .pkl')
    return df


def build_target(hits_path: str) -> pd.DataFrame:
    suffix = Path(hits_path).suffix.lower()
    if suffix == '.csv':
        return build_target_from_hits_csv(hits_path)
    if suffix == '.pkl':
        return build_target_from_hits_pickle(hits_path)
    raise ValueError(f'Unsupported hits file format: {suffix}. Use .csv or .pkl')


def choose_threshold(y_true: np.ndarray, proba: np.ndarray) -> tuple[float, float]:
    # Simple threshold search by F1. For business use, replace with a threshold based on lead capacity/cost.
    thresholds = np.linspace(0.05, 0.95, 91)
    scores = [f1_score(y_true, proba >= t, zero_division=0) for t in thresholds]
    best_idx = int(np.argmax(scores))
    return float(thresholds[best_idx]), float(scores[best_idx])


def main() -> None:
    parser = argparse.ArgumentParser(description='Train SberAuto target-action model')
    parser.add_argument('--sessions', required=True, help='Path to ga_sessions.csv or ga_sessions.pkl')
    parser.add_argument('--hits', required=True, help='Path to ga_hits.csv or ga_hits.pkl')
    parser.add_argument('--model-out', default='models/sberauto_model.pkl')
    parser.add_argument('--metrics-out', default='models/metrics.json')
    parser.add_argument('--test-size', type=float, default=0.2)
    parser.add_argument('--sample', type=int, default=0, help='Optional debug sample size after target creation; 0 = full data')
    parser.add_argument('--random-state', type=int, default=42)
    args = parser.parse_args()

    print('Reading sessions...')
    sessions = read_sessions(args.sessions)
    print(f'Sessions shape before cleaning: {sessions.shape}')

    sessions = sessions.drop_duplicates()
    sessions = sessions.drop_duplicates(subset=['session_id'], keep='first')

    print('Building target from hits...')
    target = build_target(args.hits)
    print(f'Target sessions: {len(target):,}')

    data = sessions.merge(target, on='session_id', how='left')
    data['target'] = data['target'].fillna(0).astype('int8')

    if args.sample and args.sample < len(data):
        # Stratified sample for fast local debugging.
        data, _ = train_test_split(
            data,
            train_size=args.sample,
            stratify=data['target'],
            random_state=args.random_state,
        )

    X = add_features(data)
    y = data['target'].astype(int)
    print(f'Final data shape: {X.shape}; target rate: {y.mean():.4%}')

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=args.test_size,
        random_state=args.random_state,
        stratify=y,
    )

    categorical_pipe = Pipeline([
        ('imputer', SimpleImputer(strategy='constant', fill_value='unknown')),
        ('ohe', make_ohe(min_frequency=50)),
    ])
    numeric_pipe = Pipeline([
        ('imputer', SimpleImputer(strategy='median')),
        ('scaler', StandardScaler(with_mean=False)),
    ])

    preprocess = ColumnTransformer(
        transformers=[
            ('cat', categorical_pipe, CATEGORICAL_FEATURES),
            ('num', numeric_pipe, NUMERIC_FEATURES),
        ],
        remainder='drop',
        sparse_threshold=0.3,
    )

    model = SGDClassifier(
        loss='log_loss',
        class_weight='balanced',
        penalty='l2',
        alpha=1e-5,
        max_iter=1000,
        tol=1e-3,
        n_jobs=-1,
        random_state=args.random_state,
    )

    pipeline = Pipeline([
        ('preprocess', preprocess),
        ('model', model),
    ])

    print('Training model...')
    pipeline.fit(X_train, y_train)

    proba = pipeline.predict_proba(X_test)[:, 1]
    roc_auc = roc_auc_score(y_test, proba)
    pr_auc = average_precision_score(y_test, proba)
    threshold, best_f1 = choose_threshold(y_test.to_numpy(), proba)
    pred = (proba >= threshold).astype(int)

    metrics = {
        'rows': int(len(data)),
        'target_rate': float(y.mean()),
        'roc_auc': float(roc_auc),
        'average_precision': float(pr_auc),
        'threshold': threshold,
        'f1_at_threshold': best_f1,
        'classification_report': classification_report(y_test, pred, output_dict=True, zero_division=0),
    }
    print(json.dumps(metrics, indent=2, ensure_ascii=False))

    bundle = {
        'pipeline': pipeline,
        'feature_columns': MODEL_FEATURES,
        'threshold': threshold,
        'metrics': metrics,
    }

    Path(args.model_out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.metrics_out).parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, args.model_out)
    with open(args.metrics_out, 'w', encoding='utf-8') as f:
        json.dump(metrics, f, indent=2, ensure_ascii=False)

    print(f'Model saved to: {args.model_out}')
    print(f'Metrics saved to: {args.metrics_out}')


if __name__ == '__main__':
    main()
