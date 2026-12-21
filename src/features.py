from __future__ import annotations

import re
from typing import Iterable

import numpy as np
import pandas as pd

TARGET_ACTIONS = {
    'sub_car_claim_click',
    'sub_car_claim_submit_click',
    'sub_open_dialog_click',
    'sub_custom_question_submit_click',
    'sub_call_number_click',
    'sub_callback_submit_click',
    'sub_submit_success',
    'sub_car_request_submit_click',
}

RAW_FEATURES = [
    'visit_number',
    'visit_date',
    'visit_time',
    'utm_source',
    'utm_medium',
    'utm_campaign',
    'utm_adcontent',
    'utm_keyword',
    'device_category',
    'device_os',
    'device_brand',
    'device_model',
    'device_screen_resolution',
    'device_browser',
    'geo_country',
    'geo_city',
]

CATEGORICAL_FEATURES = [
    'utm_source',
    'utm_medium',
    'utm_campaign',
    'utm_adcontent',
    'utm_keyword',
    'device_category',
    'device_os',
    'device_brand',
    'device_model',
    'device_browser',
    'geo_country',
    'geo_city',
    'is_organic',
    'is_social_ads',
    'is_mobile',
    'is_region_presence',
]

NUMERIC_FEATURES = [
    'visit_number',
    'visit_hour',
    'visit_weekday',
    'visit_month',
    'screen_width',
    'screen_height',
]

MODEL_FEATURES = CATEGORICAL_FEATURES + NUMERIC_FEATURES

ORGANIC_MEDIUMS = {'organic', 'referral', '(none)'}
SOCIAL_SOURCES = {
    'QxAxdyPLuQMEcrdZWdWb',
    'MvfHsxITijuriZxsqZqt',
    'ISrKoXQCxqqYvAZICvjs',
    'IZEXUFLARCUMynmHNBGo',
    'PlbkrSYoHuZBWfYjYnfw',
    'gVRrcxiDQubJiljoTbGm',
}
PRESENCE_CITIES = {'Moscow', 'Saint Petersburg'}


def clean_string_series(s: pd.Series) -> pd.Series:
    """Normalize empty markers in categorical columns."""
    return (
        s.astype('string')
        .str.strip()
        .replace({'': pd.NA, 'nan': pd.NA, 'None': pd.NA, '<NA>': pd.NA})
        .fillna('unknown')
    )


def parse_screen_resolution(value: object) -> tuple[float, float]:
    if pd.isna(value):
        return np.nan, np.nan
    text = str(value).lower().strip()
    match = re.match(r'^(\d+)\s*x\s*(\d+)$', text)
    if not match:
        return np.nan, np.nan
    return float(match.group(1)), float(match.group(2))


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add stable, service-friendly features from session attributes only."""
    result = df.copy()

    for col in RAW_FEATURES:
        if col not in result.columns:
            result[col] = pd.NA

    # Dates and times. Invalid values become NaT and then safe defaults.
    dt = pd.to_datetime(result['visit_date'].astype('string') + ' ' + result['visit_time'].astype('string'), errors='coerce')
    result['visit_hour'] = dt.dt.hour.fillna(-1).astype('int16')
    result['visit_weekday'] = dt.dt.weekday.fillna(-1).astype('int16')
    result['visit_month'] = dt.dt.month.fillna(-1).astype('int16')

    result['visit_number'] = pd.to_numeric(result['visit_number'], errors='coerce').fillna(1).clip(lower=1)

    parsed = result['device_screen_resolution'].apply(parse_screen_resolution)
    result['screen_width'] = parsed.apply(lambda x: x[0]).fillna(-1).astype('float32')
    result['screen_height'] = parsed.apply(lambda x: x[1]).fillna(-1).astype('float32')

    for col in CATEGORICAL_FEATURES:
        if col not in result.columns:
            result[col] = pd.NA

    # Base categorical cleanup first.
    base_cats = [
        'utm_source', 'utm_medium', 'utm_campaign', 'utm_adcontent', 'utm_keyword',
        'device_category', 'device_os', 'device_brand', 'device_model',
        'device_browser', 'geo_country', 'geo_city'
    ]
    for col in base_cats:
        result[col] = clean_string_series(result[col])

    result['is_organic'] = np.where(result['utm_medium'].isin(ORGANIC_MEDIUMS), '1', '0')
    result['is_social_ads'] = np.where(result['utm_source'].isin(SOCIAL_SOURCES), '1', '0')
    result['is_mobile'] = np.where(result['device_category'].eq('mobile'), '1', '0')
    result['is_region_presence'] = np.where(result['geo_city'].isin(PRESENCE_CITIES), '1', '0')

    for col in CATEGORICAL_FEATURES:
        result[col] = clean_string_series(result[col])

    for col in NUMERIC_FEATURES:
        result[col] = pd.to_numeric(result[col], errors='coerce').fillna(-1)

    return result[MODEL_FEATURES]


def build_target_from_hits_csv(hits_path: str, chunksize: int = 1_000_000) -> pd.DataFrame:
    """Read only session_id/event_action from a large ga_hits.csv and build session-level target."""
    target_sessions: set[str] = set()
    usecols = ['session_id', 'event_action']
    for chunk in pd.read_csv(hits_path, usecols=usecols, dtype={'session_id': 'string', 'event_action': 'string'}, chunksize=chunksize):
        mask = chunk['event_action'].isin(TARGET_ACTIONS)
        if mask.any():
            target_sessions.update(chunk.loc[mask, 'session_id'].dropna().astype(str).tolist())
    return pd.DataFrame({'session_id': list(target_sessions), 'target': 1})


def build_target_from_hits_pickle(hits_path: str) -> pd.DataFrame:
    """For pkl version. Requires enough RAM because pandas reads pickle as a whole."""
    hits = pd.read_pickle(hits_path)
    hits = hits[['session_id', 'event_action']].drop_duplicates()
    target = hits.loc[hits['event_action'].isin(TARGET_ACTIONS), ['session_id']].drop_duplicates()
    target['target'] = 1
    return target
