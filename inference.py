import pickle
import numpy as np
import pandas as pd

NUMERIC = ['year', 'km_driven', 'mileage', 'engine', 'max_power', 'seats']
CATEGORICAL = ['fuel', 'seller_type', 'transmission', 'owner']
FEATURES = NUMERIC + CATEGORICAL

def parse_features(frame):
    result = frame[FEATURES].copy()
    for col in NUMERIC:
        text = result[col].astype('string').str.strip()
        if col in ('mileage', 'engine', 'max_power'):
            text = text.str.replace(r'\s*(kmpl|km/kg|cc|bhp)\s*$', '', case=False, regex=True)
        result[col] = pd.to_numeric(text, errors='coerce').astype(float).replace([np.inf, -np.inf], np.nan)
    for col in CATEGORICAL:
        result[col] = result[col].astype(object).where(result[col].notna(), np.nan)
    return result


def load_bundle(path='model.pickle'):
    with open(path, 'rb') as file:
        return pickle.load(file)


def predict_prices(bundle, frame):
    parsed = parse_features(frame)
    return bundle['pipeline'].predict(parsed[bundle['features']])
