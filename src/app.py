from __future__ import annotations

import os
from typing import Any, Dict, List

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from src.features import add_features

MODEL_PATH = os.getenv('MODEL_PATH')
DEFAULT_MODEL_CANDIDATES = ['models/sberauto_model.pkl', 'models/sberauto_model.joblib']

app = FastAPI(title='SberAuto target action predictor', version='1.0.0')
_bundle = None


class Visit(BaseModel):
    session_id: str | None = None
    client_id: str | None = None
    visit_date: str | None = None
    visit_time: str | None = None
    visit_number: int | None = None
    utm_source: str | None = None
    utm_medium: str | None = None
    utm_campaign: str | None = None
    utm_adcontent: str | None = None
    utm_keyword: str | None = None
    device_category: str | None = None
    device_os: str | None = None
    device_brand: str | None = None
    device_model: str | None = None
    device_screen_resolution: str | None = None
    device_browser: str | None = None
    geo_country: str | None = None
    geo_city: str | None = None

    class Config:
        extra = 'allow'


class PredictRequest(BaseModel):
    visit: Visit = Field(..., description='One website visit with ga_sessions-like attributes')


class BatchPredictRequest(BaseModel):
    visits: List[Visit]


def resolve_model_path() -> str:
    if MODEL_PATH:
        return MODEL_PATH
    for path in DEFAULT_MODEL_CANDIDATES:
        if os.path.exists(path):
            return path
    return DEFAULT_MODEL_CANDIDATES[0]


def load_bundle() -> dict:
    global _bundle
    if _bundle is None:
        model_path = resolve_model_path()
        if not os.path.exists(model_path):
            raise RuntimeError(
                f'Model file not found: {model_path}. Train model first or set MODEL_PATH.'
            )
        _bundle = joblib.load(model_path)
    return _bundle


def predict_records(records: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    bundle = load_bundle()
    df = pd.DataFrame(records)
    X = add_features(df)
    proba = bundle['pipeline'].predict_proba(X)[:, 1]
    threshold = float(bundle.get('threshold', 0.5))
    return [
        {'prediction': int(p >= threshold), 'probability': float(p), 'threshold': threshold}
        for p in proba
    ]


@app.get('/health')
def health() -> dict:
    try:
        bundle = load_bundle()
        return {'status': 'ok', 'model_loaded': True, 'roc_auc': bundle.get('metrics', {}).get('roc_auc')}
    except Exception as e:
        return {'status': 'error', 'model_loaded': False, 'detail': str(e)}


@app.post('/predict')
def predict(request: PredictRequest) -> dict:
    try:
        return predict_records([request.visit.dict()])[0]
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post('/predict_batch')
def predict_batch(request: BatchPredictRequest) -> dict:
    try:
        return {'predictions': predict_records([v.dict() for v in request.visits])}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
